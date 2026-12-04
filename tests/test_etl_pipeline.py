from pathlib import Path

import pymupdf
import pytest
from qdrant_client import QdrantClient

from data.generate_sample_corpus import generate_corpus
from src.etl.chunker import chunk_page
from src.etl.parsers import DocumentPage, parse_file
from src.etl.pipeline import IngestionPipeline, MockEmbedder, point_id


def test_deterministic_corpus_and_parsers(tmp_path: Path) -> None:
    paths = generate_corpus(tmp_path, pdf_pages=3)
    with pymupdf.open(paths[0]) as pdf:
        assert len(pdf) == 3
    expected = [("pdf", 3), ("csv", 24), ("markdown", 3)]
    for path, (kind, count) in zip(paths, expected):
        pages = parse_file(path, path.name, "operations", 2)
        assert len(pages) == count
        assert all(page.document_type == kind and page.department == "operations" for page in pages)
        assert [page.page_number for page in pages] == list(range(1, count + 1))
    assert "SKU-001" in parse_file(paths[1], paths[1].name, "operations", 2)[0].text


def test_chunk_page_preserves_page_and_metadata() -> None:
    page = DocumentPage("manual.pdf", 7, "First sentence. " * 30, "pdf", "finance", 3)
    chunks = chunk_page(page, max_chars=80)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 80 for chunk in chunks)
    assert all((chunk.source_file, chunk.page_number, chunk.department, chunk.access_tier) == ("manual.pdf", 7, "finance", 3) for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_chunker_splits_topic_shift_before_size_limit() -> None:
    text = ("Inventory stock levels require counting. " * 4) + ("Contract renewal terms require legal review. " * 4)
    page = DocumentPage("guide.md", 1, text, "markdown", "sales", 1)
    chunks = chunk_page(page, max_chars=500)
    assert len(chunks) == 2
    assert "Inventory" in chunks[0].text
    assert chunks[1].text.startswith("Contract")


def test_idempotent_upsert_and_precreated_indexes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = generate_corpus(tmp_path / "corpus", pdf_pages=2)
    client = QdrantClient(":memory:")
    index_calls = []
    original_create_index = client.create_payload_index

    def record_index(*args, **kwargs):
        index_calls.append(kwargs)
        return original_create_index(*args, **kwargs)

    monkeypatch.setattr(client, "create_payload_index", record_index)
    pipeline = IngestionPipeline(client, "documents", MockEmbedder(), batch_size=2)
    assert [call["field_name"] for call in index_calls] == ["department", "access_tier"]
    assert index_calls[0]["field_schema"].is_tenant is True
    assert index_calls[1]["field_schema"].lookup is True
    assert index_calls[1]["field_schema"].range is True
    first = pipeline.ingest_file(corpus[0], "operations", 2)
    before = client.count("documents", exact=True).count
    assert before == first.chunks
    second = pipeline.ingest_file(corpus[0], "operations", 2)
    assert second == first
    assert client.count("documents", exact=True).count == before
    expected_id = point_id(chunk_page(parse_file(corpus[0], "operations/field_operations.pdf", "operations", 2)[0])[0])
    point, = client.retrieve("documents", ids=[expected_id], with_payload=True)
    assert point.id == expected_id
    assert point.payload["page_number"] in {1, 2}
    assert point.payload["department"] == "operations"
    assert point.payload["access_tier"] == 2
    pipeline.ingest_file(corpus[0], "finance", 3)
    assert client.count("documents", exact=True).count == before * 2


def test_invalid_scope_and_format(tmp_path: Path) -> None:
    path = tmp_path / "unsupported.txt"
    path.write_text("data", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        parse_file(path, path.name, "operations", 2)
    with pytest.raises(ValueError, match="access_tier"):
        parse_file(path, path.name, "operations", 5)
