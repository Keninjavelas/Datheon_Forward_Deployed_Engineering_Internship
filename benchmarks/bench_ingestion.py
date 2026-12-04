"""Measure local Qdrant ingestion throughput and batch p95 latency."""

import argparse
import json
import statistics
import tempfile
import time
import uuid
from pathlib import Path

from qdrant_client import QdrantClient

from data.generate_sample_corpus import generate_corpus
from src.etl.pipeline import IngestionPipeline, MockEmbedder


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * fraction
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def run_benchmark(corpus_dir: Path, batch_sizes: list[int], qdrant_url: str | None = None) -> list[dict]:
    paths = generate_corpus(corpus_dir)
    rows = []
    for batch_size in batch_sizes:
        with tempfile.TemporaryDirectory() as qdrant_dir:
            client = QdrantClient(url=qdrant_url) if qdrant_url else QdrantClient(path=qdrant_dir)
            collection_name = f"benchmark_{batch_size}_{uuid.uuid4().hex[:12]}" if qdrant_url else "documents"
            pipeline = IngestionPipeline(client, collection_name, MockEmbedder(), batch_size)
            latencies: list[float] = []
            original_upsert = client.upsert

            def measured_upsert(*args, **kwargs):
                started = time.perf_counter()
                result = original_upsert(*args, **kwargs)
                latencies.append(time.perf_counter() - started)
                return result

            client.upsert = measured_upsert
            started = time.perf_counter()
            results = [pipeline.ingest_file(path, "operations", 2) for path in paths]
            elapsed = time.perf_counter() - started
            total_chunks = sum(result.chunks for result in results)
            rows.append({
                "mode": "server" if qdrant_url else "local",
                "batch_size": batch_size,
                "pages": sum(result.pages for result in results),
                "chunks": total_chunks,
                "batches": sum(result.batches for result in results),
                "elapsed_seconds": round(elapsed, 3),
                "chunks_per_second": round(total_chunks / elapsed, 2),
                "batch_p95_seconds": round(percentile(latencies, 0.95), 4),
                "batch_mean_seconds": round(statistics.mean(latencies), 4),
            })
            if qdrant_url:
                client.delete_collection(collection_name)
            client.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/sample_corpus"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--qdrant-url", help="Use a live Qdrant server instead of embedded local mode")
    args = parser.parse_args()
    rows = run_benchmark(args.corpus, args.batch_sizes, args.qdrant_url)
    report = json.dumps(rows, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
