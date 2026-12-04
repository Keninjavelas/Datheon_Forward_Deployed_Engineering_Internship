# Datheon Forward-Deployed AI Platform

An integrated enterprise AI platform under development. Phase 1 provides multi-format document ingestion, deterministic chunk IDs, Qdrant storage, and a reproducible local benchmark.

## Phase 1 quickstart

Requires Python 3.11 or newer.

```bash
python -m pip install -e ".[dev]"
python -m data.generate_sample_corpus
pytest tests/test_etl_pipeline.py -q
python -m benchmarks.bench_ingestion --output benchmarks/results/ingestion.json
```

The corpus generator creates a 120-page PDF, a 24-row CSV, and a three-section Markdown document in `data/sample_corpus/`. The benchmark uses local Qdrant and deterministic mock embeddings, so it needs no external service or API key. For a server deployment, set the values shown in `.env.example`.

## Current status

Phase 1 tests pass. The generated corpus yields 147 source pages or rows and 747 chunks. Tasks 2 through 4 are planned for subsequent phases.
