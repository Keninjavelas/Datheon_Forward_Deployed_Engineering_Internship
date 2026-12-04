"""Deterministic batch ingestion into Qdrant."""

import hashlib
import math
import re
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

from qdrant_client import QdrantClient, models

from src.core.qdrant_client import VECTOR_SIZE, ensure_collection
from src.etl.chunker import Chunk, chunk_page
from src.etl.parsers import parse_file


class Embedder(Protocol):
    dimension: int

    def encode(self, texts: list[str]) -> list[list[float]]: ...


class MockEmbedder:
    """Offline deterministic token hashing; useful for repeatable tests and benchmarks."""

    dimension = VECTOR_SIZE

    def encode(self, texts: list[str]) -> list[list[float]]:
        results = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in re.findall(r"\w+", text.lower()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimension
                vector[index] += 1.0 if digest[4] & 1 else -1.0
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            results.append([value / norm for value in vector])
        return results


class SentenceTransformerEmbedder:
    dimension = VECTOR_SIZE

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


@dataclass(frozen=True)
class IngestionResult:
    pages: int
    chunks: int
    batches: int


def point_id(chunk: Chunk) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{chunk.source_file}:{chunk.page_number}:{chunk.chunk_index}"))


class IngestionPipeline:
    def __init__(self, client: QdrantClient, collection_name: str, embedder: Embedder, batch_size: int = 128):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.client = client
        self.collection_name = collection_name
        self.embedder = embedder
        self.batch_size = batch_size
        ensure_collection(client, collection_name, embedder.dimension)

    def ingest_file(
        self,
        path: Path,
        department: str,
        access_tier: int,
        source_file: str | None = None,
        document_date: str | None = None,
    ) -> IngestionResult:
        path = Path(path)
        if document_date is not None:
            date.fromisoformat(document_date)
        # Namespace the stable source identifier so identical filenames in two
        # departments cannot overwrite each other's Qdrant points.
        source_file = f"{department}/{source_file or path.name}"
        pages = parse_file(path, source_file, department, access_tier)
        chunks = [chunk for page in pages for chunk in chunk_page(page)]
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            vectors = self.embedder.encode([chunk.text for chunk in batch])
            if len(vectors) != len(batch):
                raise ValueError("Embedder returned the wrong number of vectors")
            points = []
            for chunk, vector in zip(batch, vectors):
                if len(vector) != self.embedder.dimension:
                    raise ValueError("Embedding dimension mismatch")
                points.append(
                    models.PointStruct(
                        id=point_id(chunk),
                        vector=vector,
                        payload={
                            "source_file": chunk.source_file,
                            "page_number": chunk.page_number,
                            "chunk_index": chunk.chunk_index,
                            "text": chunk.text,
                            "document_type": chunk.document_type,
                            "department": chunk.department,
                            "access_tier": chunk.access_tier,
                            "date": document_date,
                        },
                    )
                )
            self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return IngestionResult(len(pages), len(chunks), math.ceil(len(chunks) / self.batch_size))
