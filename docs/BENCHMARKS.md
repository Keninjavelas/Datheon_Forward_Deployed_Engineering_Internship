# Bastion benchmark results

Measured on 2026-12-04 on a Windows host (Intel Core i5-1335U, 15.7 GB RAM) using Python 3.11.15 and Docker Compose 2.39.2. The API image uses Python 3.12, Qdrant Server 1.20.3, and `qdrant-client` 1.20.0. These are local development measurements, not a service-level objective.

## Corpus and method

`python -m data.generate_sample_corpus` produced a 120-page PDF, 24 CSV records, and three Markdown sections. The ingestion pipeline produced 147 source pages or rows and 747 chunks. Both modes used deterministic mock embeddings with 384 dimensions. Each batch-size run used a fresh collection; elapsed time includes parsing, embedding, and upserts, but excludes corpus generation and collection/index creation. Batch p95 measures the Qdrant `upsert` call only.

Run the two modes independently:

```bash
python -m benchmarks.bench_ingestion --output benchmarks/results/ingestion_local.json
python -m benchmarks.bench_ingestion --qdrant-url http://localhost:6333 --output benchmarks/results/ingestion_server.json
```

| Batch size | Embedded local chunks/s | Embedded upsert p95 (s) | Qdrant Server chunks/s | Server upsert p95 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 212.23 | 0.1790 | 1000.66 | 0.0233 |
| 128 | 25.73 | 9.9522 | 784.90 | 0.0477 |
| 512 | 208.05 | 2.1098 | 947.55 | 0.0663 |

The embedded 128-batch measurement was unstable: two full-sequence runs measured **32.25** and **25.73** chunks/s, while an isolated rerun measured **242.67** chunks/s (upsert p95 **0.5813 s**). It should not be used to infer a batch-size trend. On this host, the networked Qdrant runs were faster than embedded mode, but the test does not isolate the cause. The local client warns that payload indexes have no effect in embedded mode. The live server reported `department` as a tenant keyword index and `access_tier` as an integer index with lookup and range enabled.

## Concurrent API load

The Dockerized API had one Uvicorn worker, `LLM_MODE=mock`, `RERANKER_MODE=mock`, and a preloaded 747-point Engineering collection. Each level sent 100 authenticated requests, alternating `/v1/rag/query` and read-only `/v1/agent/run` (50 requests each). Requests ran from the same host over localhost HTTP, without TLS or external LLM calls. Percentiles use linear interpolation over the measured request latencies.

```bash
python -m benchmarks.load_test --base-url http://localhost:8000 --output benchmarks/results/load_test.json
```

| Concurrent requests | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) | Error rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 171.73 | 60.53 | 71.89 | 78.32 | 0% |
| 25 | 161.31 | 149.09 | 225.23 | 260.76 | 0% |
| 50 | 174.99 | 224.07 | 407.30 | 435.98 | 0% |

At 50 concurrency, RAG p95 was **326.70 ms** and agent-read p95 was **427.57 ms**. These results cover retrieval, mock reranking, and mock extractive synthesis. They do not measure a downloaded cross-encoder, a paid LLM endpoint, or a multi-host VPC connection.

## Verification performed alongside measurements

- `pytest -q`: 26 tests passed; the only warning was the expected local-Qdrant payload-index warning.
- `/health/ready`: HTTP 200 with `qdrant=ok` and `state_db=ok`.
- Prometheus target: `up`; `/metrics` exported HTTP and custom `datheon_*` metrics.
- Container users: API UID 10001 and Qdrant UID 1000.
- SQLite file volume: WAL mode active; a queued approval survived an API container restart and completed afterward.
