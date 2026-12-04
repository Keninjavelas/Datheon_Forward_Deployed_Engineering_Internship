# Datheon Forward-Deployed AI Platform

An integrated enterprise AI platform under development. Phase 1 provides multi-format document ingestion, deterministic chunk IDs, Qdrant storage, and a reproducible local benchmark. Phase 2 adds signed JWT claims, Qdrant pre-filtered RBAC retrieval, reranking, and verified page citations. Phase 3 adds an ERP/CRM field agent with typed tools, retries, execution traces, and human approval for writes.

## Local quickstart

Requires Python 3.11 or newer.

```bash
python -m pip install -e ".[dev]"
python -m data.generate_sample_corpus
pytest tests/test_etl_pipeline.py -q
pytest tests/test_rbac_rag.py -q
pytest tests/test_agent_hitl.py -q
python -m benchmarks.bench_ingestion --output benchmarks/results/ingestion.json
```

The corpus generator creates a 120-page PDF, a 24-row CSV, and a three-section Markdown document in `data/sample_corpus/`. The benchmark uses local Qdrant and deterministic mock embeddings, so it needs no external service or API key. For a server deployment, set the values shown in `.env.example`.

Phase 2 runs offline with `LLM_MODE=mock` and `RERANKER_MODE=mock`. To use the local cross-encoder, install `.[semantic]` and set `RERANKER_MODE=cross-encoder`; the first run downloads the model weights. To use an OpenAI-compatible endpoint, set `LLM_MODE=openai`, `OPENAI_API_KEY`, `OPENAI_BASE_URL` (when needed), and `LLM_MODEL`. Set a unique `JWT_SECRET` of at least 32 bytes before issuing tokens. The main API app and route wiring are scheduled for Phase 4.

Phase 3's mock ERP/CRM data and approval records are held in process memory for deterministic local runs. The `/v1/mock-erp/*` router exposes scoped reads; all writes go through the agent approval flow. Durable shared state and API wiring belong to Phase 4.

## Current status

Phases 1 through 3 pass their tests. The generated corpus yields 147 source pages or rows and 747 chunks. Task 4 is planned for the next phase.
