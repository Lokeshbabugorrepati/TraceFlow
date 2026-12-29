"""API response validation for the model-backed endpoints."""
import numpy as np, pytest
from fastapi.testclient import TestClient
from graphguard.api.main import create_app
from graphguard.store.factory import connect_store


@pytest.fixture(scope="module")
def client(trained):
    ds = trained["splits"]["val"]; return TestClient(create_app(dataset=ds, store=connect_store(ds, prefer="networkx"), bundle=trained["bundle"])), ds


def test_model_endpoint_schema(client, trained):
    c, _ = client; j = c.get("/model").json()
    assert {"model_name", "feature_names", "feature_config", "threshold", "score_semantics", "meta"} <= set(j) and "NOT a probability" in j["score_semantics"]


def test_risk_endpoint_schema_and_ranges(client):
    c, ds = client; a = ds.accounts[ds.accounts.is_mule_gt == 1].account_id.iloc[0]; j = c.get(f"/accounts/{a}/risk").json()
    assert 0 <= j["model_score"] <= 1 and j["risk_band"] in ("low", "review", "high") and j["scored_at"] > 0 and j["synthetic_data"] is True
    assert "not definitive proof" in j["disclaimer"].lower() and c.get("/accounts/NOPE/risk").status_code == 404


def test_explanation_endpoint_schema(client):
    c, ds = client; a = ds.accounts[ds.accounts.is_mule_gt == 1].account_id.iloc[0]; j = c.get(f"/accounts/{a}/explanation").json()
    assert {"model_score", "risk_band", "feature_contributions", "motifs", "suspicious_transaction_ids", "transactions", "evidence_against", "limitations", "disclaimer"} <= set(j)
    assert j["feature_contributions"]["additivity_check"] is True and c.get("/accounts/NOPE/explanation").status_code == 404


def test_clusters_endpoint(client):
    c, ds = client; j = c.get("/clusters/suspicious", params={"top_frac": 0.03}).json()
    assert j["clusters"] and all(cl["n_accounts"] == len(cl["accounts"]) and 0 <= cl["mean_model_score"] <= 1 for cl in j["clusters"])
    assert c.get("/clusters/suspicious", params={"top_frac": 0.9}).status_code == 422


def _body(**kw):
    b = {"as_of_ts": 100.0, "accounts": [{"account_id": "A", "created_ts": 0.0}, {"account_id": "B", "created_ts": 0.0}],
         "transactions": [{"txn_id": "t1", "src": "A", "dst": "B", "amount": 10.0, "ts": 50.0, "channel": "UPI"}]}; b.update(kw); return b


def test_score_validation_rejects_bad_input(client):
    c, _ = client; ok = c.post("/score", json=_body()); assert ok.status_code == 200 and len(ok.json()["results"]) == 2
    t = lambda **k: {**_body()["transactions"][0], **k}
    for bad in [_body(transactions=[t(ts=500.0)]),                       # future transaction relative to as_of_ts
                _body(transactions=[t(amount=-5)]), _body(transactions=[t(src="A", dst="A")]), _body(transactions=[t(dst="ZZ")]),
                _body(transactions=[t(), t()]), _body(transactions=[t(channel="CASH")]), _body(account_ids=["ZZ"]),
                _body(accounts=[{"account_id": "A", "created_ts": 0.0}] * 2)]:
        assert c.post("/score", json=bad).status_code == 422


def test_score_with_no_transactions_and_unknown_fields(client):
    c, _ = client; r = c.post("/score", json=_body(transactions=[])); assert r.status_code == 200 and all(0 <= x["model_score"] <= 1 for x in r.json()["results"])
    assert c.post("/score", json={"as_of_ts": 1}).status_code == 422


def test_no_model_gives_503(trained):
    ds = trained["splits"]["val"]; c = TestClient(create_app(dataset=ds, store=connect_store(ds, prefer="networkx"), bundle=None))
    import os
    if not os.path.exists("models/default/pipeline.json"): assert c.get("/model").status_code == 503


def test_cors_is_an_explicit_allow_list(client):
    c, _ = client
    ok = c.get("/health", headers={"Origin": "http://localhost:5173"}); assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = c.get("/health", headers={"Origin": "http://evil.example"}); assert "access-control-allow-origin" not in bad.headers


def test_deployment_files_are_consistent():
    """Static checks on the Docker path (compose is NOT executed here): model + data are mounted, versions pinned."""
    import yaml, pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    c = yaml.safe_load((root / "docker-compose.yml").read_text())["services"]
    assert any("/app/models" in v for v in c["api"]["volumes"]) and c["api"]["environment"]["MODEL_DIR"] == "/app/models/default"
    assert any("/app/data" in v for v in c["init"]["volumes"]) and "healthcheck" in c["neo4j"] and "healthcheck" in c["api"]
    assert c["api"]["depends_on"]["init"]["condition"] == "service_completed_successfully"
    docker = (root / "Dockerfile").read_text(); assert "requirements.lock.txt" in docker
    lock = [l for l in (root / "requirements.lock.txt").read_text().splitlines() if l and not l.startswith("#")]
    assert lock and all("==" in l for l in lock)
    assert "node_modules" in (root / ".dockerignore").read_text()
    env = (root / ".env.example").read_text()
    assert not any(" #" in l for l in env.splitlines() if "=" in l and not l.startswith("#"))      # no inline comments in values
