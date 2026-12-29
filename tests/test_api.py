import pytest
from fastapi.testclient import TestClient
from graphguard.api.main import create_app, DISCLAIMER
from graphguard.store.factory import connect_store


@pytest.fixture(scope="module")
def client(ds_all):
    return TestClient(create_app(store=connect_store(ds_all, prefer="neo4j", uri="bolt://127.0.0.1:1", timeout=1)))


def test_health_reports_active_backend_and_fallback_reason(client):
    j = client.get("/health").json()
    assert j["status"] == "ok" and j["graph_backend"]["active"] == "networkx" and j["graph_backend"]["requested"] == "neo4j"
    assert j["graph_backend"]["reason"] and j["synthetic_data"] is True and j["disclaimer"] == DISCLAIMER


def test_stats_and_backend(client, ds_all):
    assert client.get("/graph/stats").json()["n_edges"] == len(ds_all.txns)
    assert client.get("/graph/backend").json()["active"] == "networkx"


def test_neighbourhood_and_transactions(client, ds_all):
    a = ds_all.accounts[ds_all.accounts.is_mule_gt == 1].account_id.iloc[0]
    j = client.get(f"/graph/neighbourhood/{a}", params={"hops": 1}).json()
    assert j["backend"] == "networkx" and any(n["id"] == a for n in j["nodes"])
    assert client.get(f"/graph/transactions/{a}", params={"direction": "in"}).json()["transactions"]


def test_error_handling(client):
    assert client.get("/graph/neighbourhood/NOPE").status_code == 404
    assert client.get("/graph/neighbourhood/x", params={"hops": 9}).status_code == 422
    assert client.get("/graph/transactions/x", params={"direction": "sideways"}).status_code == 422
    assert client.get("/graph/paths", params={"src": "a", "dst": "b"}).status_code == 404


def test_paths_endpoint(client, ds_all):
    f = ds_all.txns[ds_all.txns.is_fraud_gt == 1].iloc[0]
    assert client.get("/graph/paths", params={"src": f.src, "dst": f.dst}).json()["paths"]
