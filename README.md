# Bastion Forward-Deployed AI Platform

> This repository is structured for the Forward-Deployed Engineering deliverable
> (GitHub repository: `Datheon_Forward_Deployed_Engineering_Internship`).

A four-task enterprise AI monorepo: document ingestion, role-scoped RAG, an approval-gated ERP/CRM field agent, and a monitored FastAPI deployment. The default modes run offline without paid model calls.

## Task map

| Assignment | Implementation | Evidence |
| --- | --- | --- |
| Task 1 — ingestion and vector ETL | `src/etl/`, `data/generate_sample_corpus.py`, `benchmarks/bench_ingestion.py` | PDF, CSV, Markdown parsing; page-aware chunks; UUID5 upserts; local and server measurements |
| Task 2 — multi-tenant RAG | `src/rag/`, `src/core/security.py` | Signed JWT claims; Qdrant department and clearance pre-filters; 20-to-5 reranking; source-page and quote verification |
| Task 3 — ERP/CRM field agent | `src/agent/` | SQLite-backed mock entities; typed read and write tools; retries; structured traces; owner-bound human approval |
| Task 4 — deployment and telemetry | `src/api/`, `Dockerfile`, `docker-compose.yml`, `deploy/prometheus.yml`, `benchmarks/load_test.py` | Health probes, Prometheus metrics, non-root containers, concurrency benchmark |

## Run locally

Requires Python 3.11+ and Docker Compose for the three-service stack.

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m data.generate_sample_corpus
cp .env.example .env
# Replace JWT_SECRET_KEY in .env with a unique 32+ byte random value.
docker compose up -d --build
curl -f http://localhost:8000/health/ready
```

`.env` and generated corpus data are ignored by Git. The stack exposes the API on port 8000, Qdrant on 6333, and Prometheus on 9090. The API container runs as UID 10001, Qdrant uses its unprivileged image, and ERP/CRM plus approval records persist in SQLite WAL mode on a named volume. For a VPC deployment, follow [docs/CLIENT_INTEGRATION.md](docs/CLIENT_INTEGRATION.md).

Create a local bearer token with `src.core.security.create_dev_token(user_id, department, clearance_tier)`. Ingest the mounted sample corpus using `POST /v1/ingest` with `{"directory":".","access_tier":1}`, then call `POST /v1/rag/query` with `{"question":"Verify customer record inventory and ticket status"}`. The agent uses `POST /v1/agent/run`; sensitive writes return an `approval_id` for `POST /v1/agent/approve/{approval_id}`. The mock ERP router serves authenticated reads under `/v1/mock-erp/*`.

## Verification and measured performance

`pytest -q` passed **26 tests** across ETL, RBAC RAG, agent approvals, and API telemetry. The only local-test warning comes from embedded Qdrant, which does not activate payload indexes. Live Qdrant Server reported `department` as a tenant keyword index and `access_tier` as an integer lookup/range index. `/health/ready` returned 200, Prometheus reported its API target `up`, and an approval completed after an API container restart.

The 747-chunk corpus measured **1000.66 chunks/s** against Qdrant Server at batch size 32. A mixed 100-request API load at concurrency 50 measured **224.07 ms p50**, **407.30 ms p95**, **435.98 ms p99**, and **0% errors** using mock inference on localhost. Embedded local ingestion showed high variance at batch size 128; see the full method and results in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Runtime modes and limits

`LLM_MODE=mock`, `EMBEDDING_MODE=mock`, and `RERANKER_MODE=mock` keep tests and benchmarks deterministic and free of model downloads. `LLM_MODE=openai` supports an OpenAI-compatible `OPENAI_BASE_URL`; `RERANKER_MODE=cross-encoder` and `EMBEDDING_MODE=sentence_transformer` require the `semantic` dependency extra. For Docker, set `INSTALL_SEMANTIC=1` before building when those modes are needed.

The checked-in Compose configuration is a single-host evaluation stack. It publishes Qdrant and Prometheus ports for local inspection and uses one API replica with SQLite. Restrict those ports and move mutable state to shared services before a multi-replica deployment.

## Vercel demo

`[tool.vercel]` points Vercel's FastAPI builder to `src.api.main:app`. The standard dependencies omit the heavy `sentence-transformers` extra. In the Vercel project's environment variables, set:

```env
QDRANT_URL=:memory:
STATE_DB_PATH=/tmp/datheon_state.db
LLM_MODE=mock
EMBEDDING_MODE=mock
RERANKER_MODE=mock
JWT_SECRET_KEY=replace-with-a-unique-secret-at-least-32-characters-long
```

On a Vercel cold start, an empty in-memory collection receives a short Engineering tier-1 demo document, so an Engineering bearer token can query `/v1/rag/query` immediately. The mock ERP/CRM state, approvals, and vectors in this configuration are ephemeral and can differ across function instances. Use external Qdrant and a shared database for durable or multi-instance use.

The root URL `/` serves a self-contained demo console (`src/api/ui.html`, no external assets or build step) that mints a scoped token, runs grounded queries, and drives the approval gate end to end. `POST /v1/dev/token` mints that token and answers `403` unless `LLM_MODE=mock` or `DEV_MODE=1`, so it stays off in a deployment that talks to a real model provider.
