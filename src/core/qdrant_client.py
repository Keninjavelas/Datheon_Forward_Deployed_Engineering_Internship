"""Qdrant collection and RBAC payload index initialization."""

from qdrant_client import QdrantClient, models

from src.core.config import Settings, get_settings

VECTOR_SIZE = 384


def make_client(settings: Settings | None = None, local_path: str | None = None) -> QdrantClient:
    if local_path is not None:
        return QdrantClient(path=local_path)
    settings = settings or get_settings()
    if settings.qdrant_url == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(url=settings.qdrant_url)


def ensure_collection(client: QdrantClient, collection_name: str, vector_size: int = VECTOR_SIZE) -> None:
    """Create indexes before any points are inserted."""
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )
    info = client.get_collection(collection_name)
    existing_size = info.config.params.vectors.size
    if existing_size != vector_size:
        raise ValueError(f"Collection vector size {existing_size} != encoder size {vector_size}")
    if "department" not in info.payload_schema:
        client.create_payload_index(
            collection_name=collection_name,
            field_name="department",
            field_schema=models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
        )
    if "access_tier" not in info.payload_schema:
        client.create_payload_index(
            collection_name=collection_name,
            field_name="access_tier",
            field_schema=models.IntegerIndexParams(type=models.IntegerIndexType.INTEGER, lookup=True, range=True),
        )
