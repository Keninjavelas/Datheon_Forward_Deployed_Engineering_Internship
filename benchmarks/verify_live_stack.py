"""Assert health and active RBAC payload indexes on a live Qdrant Server."""

import argparse

import httpx
from qdrant_client import QdrantClient


def verify(api_url: str, qdrant_url: str, collection: str) -> None:
    ready = httpx.get(f"{api_url.rstrip('/')}/health/ready", timeout=10)
    ready.raise_for_status()
    assert ready.json() == {"status": "ready", "qdrant": "ok", "state_db": "ok"}
    client = QdrantClient(url=qdrant_url)
    try:
        schema = client.get_collection(collection).payload_schema
        assert schema["department"].params.is_tenant is True
        assert schema["access_tier"].params.lookup is True
        assert schema["access_tier"].params.range is True
    finally:
        client.close()
    print("ready=ok department_tenant_index=ok access_tier_lookup_range_index=ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="datheon_documents")
    args = parser.parse_args()
    verify(args.api_url, args.qdrant_url, args.collection)


if __name__ == "__main__":
    main()
