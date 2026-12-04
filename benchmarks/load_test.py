"""Concurrent HTTP benchmark of authenticated RAG and agent read workflows."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from src.core.config import get_settings
from src.core.security import create_dev_token


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


async def run_level(
    base_url: str, headers: dict[str, str], concurrency: int, requests_count: int
) -> dict:
    semaphore = asyncio.Semaphore(concurrency)
    records: list[tuple[str, float, bool]] = []
    timeout = httpx.Timeout(30.0)
    async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as client:
        async def one(index: int) -> None:
            endpoint = "/v1/rag/query" if index % 2 == 0 else "/v1/agent/run"
            body = (
                {"question": "Verify customer record inventory and ticket status"}
                if index % 2 == 0
                else {"request": "Look up inventory SKU-ENG-001"}
            )
            async with semaphore:
                started = time.perf_counter()
                try:
                    response = await client.post(endpoint, json=body, headers=headers)
                    success = 200 <= response.status_code < 300
                except httpx.HTTPError:
                    success = False
                records.append((endpoint, (time.perf_counter() - started) * 1000, success))

        started = time.perf_counter()
        await asyncio.gather(*(one(index) for index in range(requests_count)))
        elapsed = time.perf_counter() - started
    latencies = [record[1] for record in records]
    failures = sum(not record[2] for record in records)
    endpoint_stats = {}
    for endpoint in ("/v1/rag/query", "/v1/agent/run"):
        subset = [record[1] for record in records if record[0] == endpoint]
        endpoint_stats[endpoint] = {
            "requests": len(subset),
            "p50_ms": round(percentile(subset, 0.5), 2),
            "p95_ms": round(percentile(subset, 0.95), 2),
            "p99_ms": round(percentile(subset, 0.99), 2),
        }
    return {
        "concurrency": concurrency,
        "requests": requests_count,
        "elapsed_seconds": round(elapsed, 3),
        "throughput_rps": round(requests_count / elapsed, 2),
        "p50_ms": round(percentile(latencies, 0.5), 2),
        "p95_ms": round(percentile(latencies, 0.95), 2),
        "p99_ms": round(percentile(latencies, 0.99), 2),
        "error_rate": round(failures / requests_count, 4),
        "by_endpoint": endpoint_stats,
    }


async def run_benchmark(
    base_url: str, concurrency_levels: list[int], requests_per_level: int,
    user_id: str, department: str, clearance_tier: int,
) -> list[dict]:
    settings = get_settings()
    token = create_dev_token(user_id, department, clearance_tier, settings=settings)
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(base_url=base_url, timeout=10) as client:
        ready = await client.get("/health/ready")
        ready.raise_for_status()
        probe = await client.post(
            "/v1/rag/query",
            json={"question": "Verify customer record inventory and ticket status"},
            headers=headers,
        )
        probe.raise_for_status()
        if not probe.json().get("grounded"):
            raise RuntimeError("Ingest the sample corpus before benchmarking RAG")
    return [
        await run_level(base_url, headers, concurrency, requests_per_level)
        for concurrency in concurrency_levels
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/load_test.json"))
    parser.add_argument("--concurrency", type=int, nargs="+", default=[10, 25, 50])
    parser.add_argument("--requests-per-level", type=int, default=100)
    parser.add_argument("--user-id", default="benchmark-user")
    parser.add_argument("--department", default="Engineering")
    parser.add_argument("--clearance-tier", type=int, default=1)
    args = parser.parse_args()
    if args.requests_per_level < 2 or any(level < 1 for level in args.concurrency):
        parser.error("requests-per-level must be >=2 and concurrency values positive")
    rows = asyncio.run(run_benchmark(
        args.base_url, args.concurrency, args.requests_per_level,
        args.user_id, args.department, args.clearance_tier,
    ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
