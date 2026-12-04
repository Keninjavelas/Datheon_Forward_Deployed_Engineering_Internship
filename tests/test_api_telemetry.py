"""FastAPI auth, readiness, end-to-end flows, and Prometheus metrics."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from data.generate_sample_corpus import generate_corpus
from src.agent.mock_erp_crm import MockERPCRMStore
from src.api.main import create_app
from src.core.config import Settings
from src.core.security import UserClaims, create_dev_token


@pytest.fixture
def api_client(tmp_path: Path):
    corpus = tmp_path / "ingest"
    generate_corpus(corpus, pdf_pages=2)
    settings = Settings(
        _env_file=None,
        llm_mode="mock",
        reranker_mode="mock",
        qdrant_collection="api_test_documents",
        ingest_root=corpus,
        state_db_path=str(tmp_path / "state.db"),
        jwt_secret="a-unique-long-test-secret-for-api-testing",
    )
    qdrant = QdrantClient(":memory:")
    store = MockERPCRMStore(settings.state_db_path)
    app = create_app(settings=settings, qdrant_client=qdrant, state_store=store)
    with TestClient(app) as client:
        yield client, app, settings, store
    qdrant.close()
    store.close()


def _auth(settings: Settings, user_id: str = "eng-user", department: str = "Engineering", tier: int = 1) -> dict:
    token = create_dev_token(user_id, department, tier, settings=settings)
    return {"Authorization": f"Bearer {token}"}


def test_health_ready_and_degraded_probe(api_client, monkeypatch: pytest.MonkeyPatch) -> None:
    client, app, _, store = api_client
    assert client.get("/health/live").json() == {"status": "alive"}
    assert client.get("/health/ready").json() == {"status": "ready", "qdrant": "ok", "state_db": "ok"}
    with monkeypatch.context() as patch:
        def qdrant_down():
            raise ConnectionError("Qdrant unavailable")

        patch.setattr(app.state.qdrant, "get_collections", qdrant_down)
        qdrant_degraded = client.get("/health/ready")
        assert qdrant_degraded.status_code == 503
        assert qdrant_degraded.json()["qdrant"] == "unavailable"
    monkeypatch.setattr(store, "readiness_check", lambda: False)
    degraded = client.get("/health/ready")
    assert degraded.status_code == 503
    assert degraded.json()["state_db"] == "unavailable"
    assert client.get("/health/live").status_code == 200


def test_auth_rejection_and_ingest_scope(api_client) -> None:
    client, _, settings, _ = api_client
    requests = [
        ("/v1/ingest", {"directory": "."}),
        ("/v1/rag/query", {"question": "gateway"}),
        ("/v1/agent/run", {"request": "Look up SKU-ENG-001"}),
        ("/v1/agent/approve/fake", {"approved": True}),
    ]
    for path, body in requests:
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers={"Authorization": "Bearer invalid"}).status_code == 401
    assert client.get("/v1/mock-erp/inventory/SKU-ENG-001").status_code == 401
    headers = _auth(settings)
    assert client.post("/v1/ingest", json={"directory": "../"}, headers=headers).status_code == 403
    assert client.post("/v1/ingest", json={"directory": ".", "access_tier": 3}, headers=headers).status_code == 403
    assert client.post("/v1/ingest", json={"directory": ".", "department": "Finance"}, headers=headers).status_code == 422


def test_ingest_rag_agent_approval_and_metrics(api_client) -> None:
    client, _, settings, store = api_client
    headers = _auth(settings)
    ingested = client.post("/v1/ingest", json={"directory": ".", "access_tier": 1}, headers=headers)
    assert ingested.status_code == 200
    assert ingested.json()["pages"] == 29
    assert ingested.json()["chunks"] > 29
    rag = client.post(
        "/v1/rag/query",
        json={"question": "Verify customer record inventory and ticket status"},
        headers=headers,
    )
    assert rag.status_code == 200
    assert rag.json()["grounded"] is True
    assert rag.json()["citations"]
    finance = client.post(
        "/v1/rag/query",
        json={"question": "Verify customer record inventory and ticket status"},
        headers=_auth(settings, "finance-user", "Finance", 4),
    )
    assert finance.status_code == 200 and finance.json()["grounded"] is False
    read = client.post("/v1/agent/run", json={"request": "Look up inventory SKU-ENG-001"}, headers=headers)
    assert read.status_code == 200 and read.json()["status"] == "completed"
    cross_department = client.post(
        "/v1/agent/run",
        json={"request": "Update lead LEAD-FIN-001 status to proposal because client requested a revision"},
        headers=headers,
    )
    assert cross_department.status_code == 403
    claims = UserClaims(user_id="eng-user", department="Engineering", clearance_tier=1)
    before = store.get_lead_details("LEAD-ENG-001", claims)["status"]
    pending = client.post(
        "/v1/agent/run",
        json={"request": "Update lead LEAD-ENG-001 status to qualified because budget was approved"},
        headers=headers,
    )
    assert pending.status_code == 200 and pending.json()["status"] == "awaiting_approval"
    approval_id = pending.json()["pending_approval"]["approval_id"]
    denied = client.post(
        f"/v1/agent/approve/{approval_id}",
        json={"approved": True},
        headers=_auth(settings, "other-user", "Engineering", 4),
    )
    assert denied.status_code == 403
    assert store.get_lead_details("LEAD-ENG-001", claims)["status"] == before
    approved = client.post(f"/v1/agent/approve/{approval_id}", json={"approved": True}, headers=headers)
    assert approved.status_code == 200 and approved.json()["status"] == "completed"
    assert store.get_lead_details("LEAD-ENG-001", claims)["status"] == "qualified"
    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    for metric in (
        "http_requests_total",
        "datheon_rag_stage_seconds",
        "datheon_llm_tokens_total",
        "datheon_guardrail_triggers_total",
        "datheon_agent_hitl_total",
    ):
        assert metric in metrics.text


def test_root_serves_demo_console(api_client) -> None:
    client, _, _, _ = api_client
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Datheon" in response.text
    assert "/v1/rag/query" in response.text
    assert "/" not in client.get("/openapi.json").json()["paths"]


def test_dev_token_mints_usable_claims(api_client) -> None:
    client, _, _, _ = api_client
    minted = client.post(
        "/v1/dev/token",
        json={"user_id": "field-user", "department": "Engineering", "clearance_tier": 2},
    )
    assert minted.status_code == 200
    body = minted.json()
    assert body["token_type"] == "bearer"
    assert body["claims"] == {"user_id": "field-user", "department": "Engineering", "clearance_tier": 2}
    assert body["expires_in"] == 3600
    authorized = client.post(
        "/v1/rag/query",
        json={"question": "gateway"},
        headers={"Authorization": f"Bearer {body['access_token']}"},
    )
    assert authorized.status_code == 200
    assert client.post(
        "/v1/dev/token",
        json={"user_id": "u", "department": "Engineering", "clearance_tier": 9},
    ).status_code == 422


def test_dev_token_is_gated_outside_mock_and_dev_mode(tmp_path: Path) -> None:
    base = {
        "_env_file": None,
        "llm_mode": "openai",
        "openai_api_key": "sk-not-used-in-this-test",
        "qdrant_url": ":memory:",
        "qdrant_collection": "dev_token_gate_documents",
        "state_db_path": str(tmp_path / "gate.db"),
        "jwt_secret": "a-unique-long-test-secret-for-dev-token-gate",
    }
    payload = {"user_id": "u", "department": "Engineering", "clearance_tier": 1}
    with TestClient(create_app(settings=Settings(**base))) as client:
        blocked = client.post("/v1/dev/token", json=payload)
        assert blocked.status_code == 403
        assert "disabled" in blocked.json()["detail"]
    with TestClient(create_app(settings=Settings(**base, dev_mode=True))) as client:
        assert client.post("/v1/dev/token", json=payload).status_code == 200


def test_vercel_memory_mode_seeds_cold_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VERCEL", "1")
    assert Settings(_env_file=None, qdrant_url=":memory:").state_db_path == "/tmp/datheon_state.db"
    settings = Settings(
        _env_file=None,
        qdrant_url=":memory:",
        state_db_path=str(tmp_path / "vercel-state.db"),
        jwt_secret="a-unique-long-test-secret-for-vercel-demo",
    )
    with TestClient(create_app(settings=settings)) as client:
        assert client.get("/health/ready").status_code == 200
        rag = client.post(
            "/v1/rag/query",
            json={"question": "What should I verify before confirming a field visit?"},
            headers=_auth(settings),
        )
        assert rag.status_code == 200
        assert rag.json()["grounded"] is True
        assert rag.json()["citations"][0]["source_file"] == "Engineering/demo_seed.md"
        cross_department = client.post(
            "/v1/rag/query",
            json={"question": "What should I verify before confirming a field visit?"},
            headers=_auth(settings, "finance-user", "Finance", 4),
        )
        assert cross_department.status_code == 200
        assert cross_department.json()["grounded"] is False
