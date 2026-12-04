# Bastion client integration guide

## Architecture and deployment boundary

```text
Authenticated client
       |
       | HTTPS at VPC ingress / reverse proxy
       v
FastAPI (UID 10001) -----> Qdrant Server (UID 1000)
  |       |                     tenant + tier payload indexes
  |       +----> RAG retrieval, reranking, citation verifier
  +------------> ERP/CRM agent, read tools, approval gate
  |
  +----> SQLite WAL on datheon_state volume
  +----> /metrics <----- Prometheus
```

The checked-in Compose file is a single-host integration stack. It publishes ports 8000 (API), 6333 (Qdrant), and 9090 (Prometheus) for local evaluation. In a client VPC, put a TLS ingress in front of the API, restrict Qdrant and Prometheus ports to private subnets or remove their host port mappings, and provide a persistent volume for `/app/data`. Use a secret manager for `JWT_SECRET_KEY` and external LLM credentials. Keep one API replica while SQLite is the approval store; migrate ERP/CRM and pending approvals to PostgreSQL plus a shared queue or Redis before horizontal scaling.

## Start and verify

```bash
cp .env.example .env
# Replace JWT_SECRET_KEY in .env with a unique value from: python -c "import secrets; print(secrets.token_hex(32))"
python -m data.generate_sample_corpus
docker compose up -d --build
curl -f http://localhost:8000/health/live
curl -f http://localhost:8000/health/ready
curl -f http://localhost:8000/metrics
python -m benchmarks.verify_live_stack
```

The `.env` file is ignored by Git. The API uses mock LLM, mock reranker, and mock embeddings by default. For local cross-encoder and embedding models, set `INSTALL_SEMANTIC=1` before building and choose `RERANKER_MODE=cross-encoder` and/or `EMBEDDING_MODE=sentence_transformer`. The first startup downloads model weights. To use an OpenAI-compatible endpoint, set `LLM_MODE=openai`, `OPENAI_API_KEY`, `LLM_MODEL`, and optionally `OPENAI_BASE_URL`.

| Variable | Purpose | Local default |
| --- | --- | --- |
| `JWT_SECRET_KEY` | HS256 signing secret, at least 32 bytes | Required replacement in `.env` |
| `QDRANT_URL` | Qdrant HTTP endpoint | `http://localhost:6333`; Compose overrides to `http://qdrant:6333` |
| `QDRANT_COLLECTION` | Document vector collection | `datheon_documents` |
| `STATE_DB_PATH` | ERP/CRM and approval SQLite path | `:memory:`; Compose overrides to `/app/data/datheon_state.db` |
| `INGEST_ROOT` | Allowed source directory for ingestion | `data/sample_corpus`; Compose overrides to `/app/data/ingest` |
| `LLM_MODE` | `mock` or `openai` | `mock` |
| `OPENAI_API_KEY` | External provider credential | Empty |
| `OPENAI_BASE_URL` | OpenAI-compatible provider URL | Empty (OpenAI default) |
| `LLM_MODEL` | Provider model ID | `gpt-4o-mini` |
| `EMBEDDING_MODE` | `mock` or `sentence_transformer` | `mock` |
| `RERANKER_MODE` | `mock` or `cross-encoder` | `mock` |
| `MIN_RERANK_SCORE` | Confidence threshold from 0 to 1 | `0.35` |
| `INSTALL_SEMANTIC` | Docker build argument for model dependencies | `0` |

`PIP_TRUSTED_HOST` is an optional **build-only** workaround for networks whose TLS interception certificate is not trusted by the Docker builder. Leave it unset in normal deployments; it disables pip's certificate verification for the listed hosts.

## JWT authorization contract

Every `/v1/*` request and mock ERP read needs `Authorization: Bearer <JWT>`. The HS256 payload includes `user_id`, a matching `sub`, `department`, `clearance_tier` in the range 1–4, and `exp`. The service verifies signature and expiry. Query and agent request bodies reject department and clearance fields. Qdrant applies `department == claims.department` and `access_tier <= claims.clearance_tier` **inside** `query_points` before vector scoring. Document ingestion uses the caller's department and rejects a requested document `access_tier` above caller clearance.

For local evaluation, create a short-lived token without printing the signing secret:

```bash
python -c "from src.core.security import create_dev_token; print(create_dev_token('field-user','Engineering',2))"
```

Set the output as `TOKEN` in your shell. In production, issue signed tokens from the client's identity service and rotate the secret through a controlled rollout. A missing, malformed, expired, or invalidly signed token returns HTTP 401. Cross-department actions and unauthorized approvals return HTTP 403.

The same token can be minted over HTTP while the service runs in mock or dev mode:

```bash
curl -H 'Content-Type: application/json' \
  -d '{"user_id":"field-user","department":"Engineering","clearance_tier":2}' \
  http://localhost:8000/v1/dev/token
```

`POST /v1/dev/token` answers `403` when `LLM_MODE` is not `mock` and `DEV_MODE` is off, so a deployment bound to a real model provider cannot mint identities. It still returns a token with exactly the requested scope, so treat it as a development convenience, not an identity provider. The root URL `/` serves a demo console that uses this endpoint.

## API examples

All examples use `http://localhost:8000` for the local stack. Replace it with the TLS ingress URL in a VPC.

```bash
curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"directory":".","access_tier":1}' \
  http://localhost:8000/v1/ingest

curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"Verify customer record inventory and ticket status"}' \
  http://localhost:8000/v1/rag/query

curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"request":"Look up inventory SKU-ENG-001"}' \
  http://localhost:8000/v1/agent/run

curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"request":"Update lead LEAD-ENG-001 status to qualified because budget was approved"}' \
  http://localhost:8000/v1/agent/run
```

The write request returns `status=awaiting_approval` and an `approval_id` without changing ERP/CRM state. A human reviewer then calls:

```bash
curl -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"approved":true}' \
  http://localhost:8000/v1/agent/approve/APPROVAL_ID
```

The approval token must belong to the same `user_id` and `department` that queued the action. Set `approved` to `false` to cancel it. Reusing a resolved approval returns HTTP 409. The mock ERP router exposes authenticated **reads** at `/v1/mock-erp/inventory/{sku}`, `/v1/mock-erp/leads/{lead_id}`, and `/v1/mock-erp/tickets?status=open`; direct HTTP writes are disabled so clients cannot bypass the approval gate.

## Telemetry and runbook

`/metrics` exports HTTP request metrics plus `datheon_rag_stage_seconds{stage}`, `datheon_llm_tokens_total{department,token_type}`, `datheon_guardrail_triggers_total{reason}`, and `datheon_agent_hitl_total{tool_name,decision}`. Prometheus scrapes the API every 15 seconds. Protect this endpoint at the ingress because metric labels reveal department names.

`/health/live` performs no external I/O. `/health/ready` checks Qdrant with `get_collections()` and SQLite with `PRAGMA quick_check`; it returns 503 when either dependency is unavailable. If readiness fails, inspect `docker compose logs api qdrant`, Qdrant's `/readyz`, disk space and volume permissions, then confirm the Qdrant collection and its `department` and `access_tier` indexes. SQLite uses WAL on the named volume. Back up the SQLite file with a database-aware snapshot or SQLite backup API rather than copying only the main `.db` file while writes are active.
